#!/usr/bin/env python3
"""Small project/diagnostic helpers. All scientific scheduling stays in Snakemake."""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterable
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "workflow/scripts"))
# The project lock goes first: a locked project's command is handed to its locked release here,
# before the control modules below (some run code at import) are loaded from this checkout.
# control.lock imports only the standard library and control.identity.
from control import lock as project_lock

if __name__ == "__main__":
    try:
        project_lock.dispatch(REPO, sys.argv[1:])
    except project_lock.IdentityError as _problem:
        from control.errors import render_error

        _config = project_lock.config_argument(sys.argv[1:])
        print("\n".join(render_error(_problem, config=_config)), file=sys.stderr)
        raise SystemExit(2) from None

from control.append import check_state, refuse_changed_resume, request_append
from control.config import (
    ConfigError,
    DISCOVERED,
    MODULES,
    Context,
    load_context,
    read_yaml,
    resolve,
)
from control.command_line import CONFIGURED_COMMANDS, build_parser
from control.modules import module_templates
from control.dbguide import REQUIRED_MARKER, build_guidance, render_guidance
from control.detach import follow_instructions, start_detached
from control.errors import REGISTRY, render_error
from control.identity import IdentityError, execution_environment, execution_record
from control.intake import intake_errors
from control.preflight import disk_errors
from control.keepgoing import WARNING as KEEP_GOING_WARNING, keep_going_requested
from control.rehearse import build_rehearsal, describe as describe_rehearsal
from control.release import create_release, verify_release
from control.profile import verify_profile
from control.smoke import smoke_environments
from control.snapshot import freeze_configuration, source_assets
from control import doctor, envlock, intake_scan, methods, skills_install
from control.inspection import inspect_workflow, snakemake_base
from control.audit import render as render_audit, audit as run_audit, write_audit
from control.export import write_export
from control.crate import write_crate
from control.status import render_suggestion
from control.suggestions import project_suggestions
from control.project_files import write_project_files
from control.stages import load_stages, until_arguments
from control.native import check_native, split_native
from control.status import build_report, orphaned_jobs, recover_stale_guard, render_text

REMOVED_COMMANDS = {
    "release-guard": "release-guard was removed: `resume` now records an interrupted attempt and clears a "
    "stale guard itself (same host, dead pid). Run `status` for the exact command.",
    "migrate": "migrate was removed: configurations no longer declare defaults_contract, and each run "
    "records its effective configuration. Use your configuration as it is; set a new run.directory "
    "for a new run.",
}


STAGES = load_stages(REPO, MODULES)


def snakemake(
    repo: Path, source: Path, directory: str | Path, args: argparse.Namespace, native: bool = True
) -> list[str]:
    """The Snakemake command; ``native=False`` leaves out --stage and the flags given after --."""
    return [
        *snakemake_base(repo, source, directory),
        *cores_option(args),
        *(
            until_arguments(STAGES, getattr(args, "stage", None), getattr(args, "enabled", None))
            if native
            else []
        ),
        *(getattr(args, "native", []) if native else []),
    ]


def cores_option(args: argparse.Namespace) -> list[str]:
    """An explicit --cores wins; otherwise a profile decides, and without a profile one core is used."""
    if args.cores is not None:
        return ["--cores", str(args.cores)]
    return [] if args.profile else ["--cores", "1"]


CONDA_CACHE_OPERATION_REFUSED = 97


def plan_with_conda_prefix(command: list[str], prefix: Path) -> int:
    """Guard the cache in the controller that applies native flags and profiles."""
    snakemake_bin = Path(command[0]).resolve()
    interpreters = [snakemake_bin.with_name(name) for name in ("python", "python3")]
    try:
        with snakemake_bin.open("rb") as launcher:
            shebang = launcher.readline(512).decode(errors="replace").strip()
    except OSError:
        shebang = ""
    if shebang.startswith("#!"):
        interpreter = Path(shebang[2:].strip())
        if interpreter.is_absolute() and interpreter.name.startswith("python"):
            interpreters.insert(0, interpreter)
    python = next(
        (str(path) for path in interpreters if path.is_file() and os.access(path, os.X_OK)), sys.executable
    )
    # Snakemake's maintenance commands bypass dry-run. Intercept its dispatch after the native CLI
    # has merged profiles and parsed flags. The regular entry point still owns all other behavior.
    guard = f"""
import sys

try:
    from snakemake import cli
except ImportError as error:
    sys.exit(f"Cannot load Snakemake in {{sys.executable}}: {{error}}")

dispatch = cli.args_to_api

def guarded_dispatch(args, parser):
    if args.conda_cleanup_envs or args.conda_create_envs_only:
        sys.exit({CONDA_CACHE_OPERATION_REFUSED})
    return dispatch(args, parser)

cli.args_to_api = guarded_dispatch
cli.main()
"""
    status = subprocess.call(
        [python, "-P", "-c", guard, *command[1:], "--conda-prefix", str(prefix.resolve())]
    )
    if status == CONDA_CACHE_OPERATION_REFUSED:
        raise ConfigError(
            "Conda environment creation or cleanup can modify the cache even on a dry run. "
            "Use --list-conda-envs to inspect the cache.",
            code="RUN008",
        )
    return status


def print_notices(ctx: Context) -> None:
    for notice in getattr(ctx, "notices", []):
        print(notice, file=sys.stderr)


def inspect_configuration(source: Path, args: argparse.Namespace) -> tuple[Context, dict]:
    """The loaded configuration and what a dry run of its workflow saw, with the paths that are missing."""
    ctx = load_context(source, REPO)
    print_notices(ctx)
    result, data = inspect_workflow(lambda tmp: snakemake(REPO, source, tmp, args, native=False))
    error = (data or {}).get("error")
    if error:
        # Relay the error an input function raised, with the registered code it was raised with.
        problem = ConfigError(error["message"], code="RUN001")
        problem.code = error["code"] if error["code"] in REGISTRY else "RUN001"
        raise problem
    if result.returncode:
        raise ConfigError((result.stderr + result.stdout).strip(), code="RUN001")
    if data is None:
        raise ConfigError("Workflow did not produce inspection metadata", code="RUN001")
    # The workflow evaluated every enabled rule's input functions; adopt the paths it saw, so
    # intake and disk checks look at the same reads the jobs would read.
    ctx.input_paths |= {Path(path) for path in data["input_paths"]}
    data["input_paths"] = sorted({str(path) for path in ctx.input_paths})
    missing = [path for path in data["input_paths"] if not Path(path).exists()]
    missing += [entry["path"] for entry in data["requirements"] if not Path(entry["path"]).exists()]
    data["missing_paths"] = sorted(set(missing))
    data["validation"] = "configuration_and_paths_only"
    return ctx, data


def databases_file_of(source: Path) -> Path | None:
    """The databases file a configuration points at, or None when it has none."""
    try:
        raw = read_yaml(source)
    except (ConfigError, OSError, ValueError):
        return None
    reference = raw.get("databases") if isinstance(raw, dict) else None
    return resolve(reference, Path(source).parent) if reference else None


def database_guidance(source: Path, inspection: dict | None = None, error_text: str = "") -> list[dict]:
    """Per-resource setup blocks for databases the project still needs (never raises)."""
    missing = {}
    for entry in (inspection or {}).get("requirements", []):
        if entry.get("kind") == "database" and not Path(entry["path"]).exists():
            missing[entry["name"]] = entry["path"]
    try:
        return build_guidance(
            REPO,
            databases_file_of(source),
            missing=missing,
            error_text=error_text,
            scan_file=inspection is None,
        )
    except (ConfigError, OSError, ValueError, KeyError):
        return []


def print_database_guidance(items: list[dict]) -> None:
    text = render_guidance(items, REPO)
    if text:
        print("\n".join(text), file=sys.stderr)


def unlocked_project(command: str, ctx: Context, source: Path) -> bool:
    """True when this `run` should write the project's first lock; otherwise a notice if unlocked.

    resume and add continue a run that its identity already ties to its code (IDN002): no notice.
    """
    if command not in project_lock.DISPATCHED or command in ("resume", "add"):
        return False
    if project_lock.find_lock(source) is not None:
        return False
    reason = None
    if command == "run":
        project = getattr(ctx, "project", None)
        if project is None or project_lock.has_history(project, getattr(ctx, "run", None)):
            reason = None if project is None else "the project has earlier runs"
        elif project not in source.parents:
            reason = f"the configuration is outside the project root {project}"
        else:
            reason = project_lock.checkout_problem(REPO)
            if reason is None:
                return True
    if getattr(ctx, "project", None) is not None:
        print(project_lock.unlocked_notice(ctx.project, source, reason), file=sys.stderr)
    return False


def report_problems(problems: Iterable[Exception], config: Path) -> None:
    """Print every preflight problem with its NEXT line; the caller decides whether to stop."""
    for problem in problems:
        print("\n".join(render_error(problem, config=config)), file=sys.stderr)


def project_id_of(args: argparse.Namespace, project: Path) -> str:
    valid_name = re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", project.name)
    return args.id or (project.name if valid_name else "study")


def new_project_lock_line(project: Path, config: Path, packaged_release: Path | None) -> str:
    if packaged_release is not None:
        from control.module_release import install_project_release

        return install_project_release(REPO, project, packaged_release)
    return project_lock.lock_line_for_new_project(REPO, project, config)


def import_layout(args: argparse.Namespace, project: Path, packaged_release: Path | None = None) -> None:
    """`init --import-layout LAYOUT --from-run DIR --from-stage NAME`: continue an earlier workflow's run."""
    from control import layout_import

    layout = layout_import.check_options(args, project)
    found = layout_import.scan(layout, args.from_run, args.from_stage)
    lock_existed = (project / project_lock.LOCK_NAME).exists()
    result = layout_import.write_project(
        REPO,
        project,
        found,
        args.recipe or layout_import.DEFAULT_RECIPE,
        project_id_of(args, project),
        pilot_samples=args.pilot_samples,
        pilot_votus=args.pilot_votus,
        no_mags=args.no_mags,
        command=["python", "scripts/pipeline.py", *getattr(args, "argv", [])],
    )
    write_project_files(project)
    config = result["config"]
    votus = f", {result['votus']} vOTUs" if result["votus"] else ""
    print(config)
    print(
        f"Imported {result['samples']} samples{votus} from stage {args.from_stage} of {layout.name} "
        f"({found.run}), read in place; record: {result['record']}. No analysis was launched."
    )
    if result["next_steps"]:
        print(f"Read {result['next_steps']} for the exact commands.")
    else:
        print(f"NEXT: python scripts/pipeline.py check --config {config}")
    if not lock_existed or packaged_release is not None:
        print(new_project_lock_line(project, config, packaged_release), file=sys.stderr)


def refuse_project_in_repository(project: Path, repo: Path, packaged_modules: bool) -> None:
    """A project and this checkout stay apart, except a project holding its own packaged release."""
    managed_package = packaged_modules and repo.parent == project_lock.releases_of(project)
    if repo == project or repo in project.parents or (project in repo.parents and not managed_package):
        raise ConfigError(f"Project must be separate from the source repository: {project}", code="PRJ002")


def initialize_from_recipe(
    args: argparse.Namespace, project: Path, product_flags: list[str], packaged_release: Path | None
) -> None:
    """`init --recipe`: the recipe's configuration, with the products the flags name read in place."""
    from control import adopt_products
    from control.recipes import load_recipe, write_recipe_project

    products = None
    if product_flags:
        adopt_products.check_recipe(load_recipe(REPO, args.recipe))
        products = adopt_products.collect(args)

    config_path = write_recipe_project(REPO, project, args.recipe, project_id_of(args, project), products)
    write_project_files(project)
    print(config_path)
    print(f"Read {project / 'NEXT-STEPS.md'} for the exact commands; no analysis was launched.")
    print(new_project_lock_line(project, config_path, packaged_release), file=sys.stderr)


def copy_module_templates(config_dir: Path) -> list[str]:
    """Copy every module's default settings next to the configuration; the modules' names."""
    templates = module_templates(REPO)
    for name, path in templates.items():
        target = config_dir / "modules" / f"{name}.yaml"
        target.parent.mkdir(exist_ok=True)
        if target.exists():
            raise ConfigError(f"Refusing overwrite: {target}", code="PRJ001")
        shutil.copyfile(path, target)
    return list(templates)


def initialize_from_templates(args: argparse.Namespace, project: Path, packaged_release: Path | None) -> None:
    """Plain `init`: every module's template, all disabled."""
    config_dir = project / "configs/default"
    if (config_dir / "config.yaml").exists():
        raise ConfigError("Configuration already exists; refusing overwrite", code="PRJ001")
    config_dir.mkdir(parents=True, exist_ok=True)
    names = copy_module_templates(config_dir)
    config = {
        "schema_version": 1,
        "project": {"id": project_id_of(args, project), "root": "../.."},
        "assay": args.assay,
        "samples": "samples.tsv",
        "run": {"directory": "runs/run-001"},
        "databases": "databases.yaml",
        "inputs": {},
        "modules": {name: {"enabled": False, "config": f"modules/{name}.yaml"} for name in names},
    }
    (config_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (config_dir / "databases.yaml").write_text("# Add only resources required by selected tools.\n{}\n")
    sample_file = project / "samples.tsv"
    if not sample_file.exists():
        sample_file.write_text("sample\tread1\tread2\tcontigs\tviral_candidates\n")
    write_project_files(project)
    print(config_dir / "config.yaml")
    print("Fill samples.tsv and explicitly enable desired modules; no analysis was launched.")
    print(new_project_lock_line(project, config_dir / "config.yaml", packaged_release), file=sys.stderr)


def initialize(args: argparse.Namespace) -> int:
    """`init`: from an earlier workflow's run, a recipe, or the module templates."""
    from control import adopt_products, layout_import

    project = args.project.resolve()
    repo = REPO.resolve()
    packaged_modules = bool(DISCOVERED) and (repo / "release.json").is_file()
    refuse_project_in_repository(project, repo, packaged_modules)
    packaged_release = None
    if packaged_modules:
        from control.module_release import project_release

        packaged_release = project_release(repo, project)
    if layout_import.requested(args):
        import_layout(args, project, packaged_release)
        return 0
    product_flags = [name for name in adopt_products.FLAGS if getattr(args, name, None)]
    recipe = getattr(args, "recipe", None)
    if product_flags and not recipe:
        raise ConfigError(
            "--catalog and the matrix flags need --recipe catalog-to-virome-ecology", code="CFG006"
        )
    if recipe:
        initialize_from_recipe(args, project, product_flags, packaged_release)
    else:
        initialize_from_templates(args, project, packaged_release)
    return 0


ADOPTED_FILES = ("samples.tsv", "site.yaml", "PLAN.md", ".gitignore", "NEXT-STEPS.md", "virostack.lock")


def adopted_files(project: Path) -> set[Path]:
    """The files `adopt` may write that exist now."""
    candidates = [*project.glob("configs/*/*.yaml"), *(project / name for name in ADOPTED_FILES)]
    return {path for path in candidates if path.is_file()}


def adopt_folder(args: argparse.Namespace) -> int:
    """`adopt`: write what an existing folder lacks (configuration, project files) and a report."""
    from control.project_adopt import scan, write_report

    project = args.project.resolve()
    if not project.is_dir():
        raise ConfigError(f"No such folder to adopt: {project}", code="PRJ005")
    before = adopted_files(project)
    configs = sorted(project.glob("configs/*/config.yaml"))
    if not configs:
        initialize(args)
        configs = sorted(project.glob("configs/*/config.yaml"))
    else:
        write_project_files(project)
    found = scan(project)
    report = write_report(
        project, found, configs[0] if configs else None, sorted(adopted_files(project) - before)
    )
    print(report)
    print(
        f"Read {report.name}: {len(found['reads'])} read files, {len(found['sequences'])} sequence files found; "
        "nothing was moved or deleted.",
        file=sys.stderr,
    )
    return 0


def extend(args: argparse.Namespace) -> int:
    """New run that adds modules and explicitly reuses verified products of a finished run."""
    from control.reuse_extend import extend_run

    lines = extend_run(
        REPO, args.from_run, args.config, args.output, args.run, args.reuse, args.dry_run, args.detail
    )
    print("\n".join(lines))
    return 0


def print_smoke(summary: dict[str, list[str]]) -> None:
    """One line per outcome of the environment smoke test."""
    print(
        "Environment smoke test: tested "
        + (", ".join(summary["tested"]) or "none")
        + "; already passed "
        + (", ".join(summary["cached"]) or "none")
    )
    if summary["no_spec"]:
        print("No smoke commands in workflow/envs/smoke.yaml for: " + ", ".join(summary["no_spec"]))


def rehearse(args: argparse.Namespace, source: Path) -> int:
    """Run the selected DAG on a read subsample in a separate run; never touches the real run."""
    ctx = load_context(source, REPO)
    info = build_rehearsal(ctx, REPO, args.rehearse_pairs)
    print("\n".join(describe_rehearsal(info, ctx.run)))
    forwarded = ["run", "--config", str(info["config"])]
    for flag in ("cores", "profile", "conda_prefix", "stage"):
        value = getattr(args, flag)
        if value is not None:
            forwarded += ["--" + flag.replace("_", "-"), str(value)]
    forwarded += [flag for flag, on in (("--detach", args.detach), ("--keep-going", args.keep_going)) if on]
    return main(forwarded + (["--", *args.native] if args.native else []))


def show_status(args: argparse.Namespace) -> int:
    """One report (text, --json or --brief), or --watch until the run stops running."""
    if args.watch:
        from control.monitor import watch

        try:
            return watch(lambda: build_report(args.run, args.config, REPO), args.interval)
        except KeyboardInterrupt:
            print()
            return 130
    report = build_report(args.run, args.config, REPO)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(report["brief"] if args.brief else render_text(report))
    return 0


def manage_skills(args: argparse.Namespace) -> int:
    chosen = args.assistants or list(skills_install.DEFAULT_TARGETS)
    targets = tuple(skills_install.TARGETS) if "all" in chosen else tuple(dict.fromkeys(chosen))
    if args.dir:
        targets = targets[:1]
    act = skills_install.install if args.action == "install" else skills_install.inspect
    items = act(REPO, targets, args.dir.expanduser().resolve() if args.dir else None)
    print("\n".join(skills_install.report(items)))
    if args.action == "status" and any(item.state != "current" for item in items):
        print("Install or refresh: python scripts/pipeline.py skills install")
        return 1
    return 0


def write_lock(args: argparse.Namespace) -> int:
    """`lock --config C` freezes this clean checkout; `lock --from-run RUN` pins the run's release."""
    if args.config is not None:
        if args.project or args.commit:
            raise ConfigError("--project and --commit go with --from-run, not --config", code="LCK010")
        project = project_lock.project_of_config(args.config)
        existing = project_lock.find_lock(args.config)
        if existing is not None:
            raise IdentityError(f"The project already has a lock: {existing}", code="LCK006")
        path, data = project_lock.lock_checkout(REPO, project)
        print(project_lock.describe(path, data))
        return 0
    path, data, note = project_lock.lock_from_run(REPO, args.from_run, args.project, args.commit)
    print(project_lock.describe(path, data))
    if note:
        print(note, file=sys.stderr)
    return 0


def upgrade(args: argparse.Namespace) -> int:
    """Preview a checkout or package upgrade; --accept rewrites the lock."""
    path = project_lock.find_lock(args.config)
    if path is None:
        raise IdentityError(f"No project lock above {args.config.resolve()}", code="LCK007")
    lock = project_lock.read_lock(path)
    source, package_id = REPO, None
    if args.module_release is not None:
        from control.module_release import package_release_id

        source = args.module_release.expanduser().resolve()
        package_id = package_release_id(source)
    locked = project_lock.ensure_release(path.parent, lock, REPO)
    print(
        "\n".join(
            project_lock.upgrade_report(
                source,
                args.config,
                path,
                lock,
                locked,
                require_compatible=args.accept and package_id is not None,
            )
        )
    )
    if args.accept and (package_id or project_lock.release_id_of(source)) != lock["release_id"]:
        path, data = project_lock.accept_upgrade(source, path, lock, package_id=package_id)
        print("Accepted: " + project_lock.describe(path, data))
    return 0


class UsageError(Exception):
    """Words that parse but do not go together; reported the way argparse reports a wrong flag."""


def check_claims(args: argparse.Namespace) -> int:
    from control.claims import check_text, load_claims, render as render_claims

    findings = check_text(args.text.read_text(), load_claims(REPO))
    print("\n".join(render_claims(findings, str(args.text))))
    return 1 if findings else 0


def vary_setting(args: argparse.Namespace) -> int:
    from control.sensitivity import vary

    setting, _, value = args.setting.partition("=")
    path = vary(args.config, setting, value, args.run_dir, args.label, REPO)
    print(path)
    print(
        f"NEXT: reuse what the change does not affect: {project_lock.PIPELINE} extend --from-run "
        f"FINISHED_RUN --config {path} --output EXTENDED.yaml --run {args.run_dir} --dry-run; after "
        f"both runs finish: {project_lock.PIPELINE} compare --run FINISHED_RUN --run {args.run_dir} "
        "--output DIR",
        file=sys.stderr,
    )
    return 0


def compare_runs(args: argparse.Namespace) -> int:
    from control.sensitivity import write_comparison

    if len(args.runs) != 2:
        raise UsageError("compare takes exactly two --run")
    first, second = (run.resolve() for run in args.runs)
    written = write_comparison(first, second, args.output.resolve(), sample_scope=args.samples)
    print("\n".join(map(str, written)))
    return 0


def report_directory(args: argparse.Namespace, run: Path) -> Path:
    """Where a document about a run goes: --output, or PROJECT/COMMAND/RUN_NAME next to runs/."""
    if args.output:
        return args.output.resolve()
    if run.parent.name != "runs":
        raise UsageError(f"{args.command} needs --output when the run is not under PROJECT/runs/")
    return (run.parent.parent / args.command / run.name).resolve()


def write_run_report(args: argparse.Namespace) -> int:
    """`methods`, `audit`, `export` and `crate`: one document from a finished run's records."""
    run = args.run.resolve()
    out = report_directory(args, run)
    write = {
        "methods": methods.write_methods,
        "audit": write_audit,
        "export": write_export,
        "crate": write_crate,
    }
    extra = {"licence": args.license} if args.command == "crate" else {}
    print("\n".join(map(str, write[args.command](run, out, REPO, **extra))))
    if args.command == "audit":
        print("\n".join(render_audit(run_audit(run, REPO))), file=sys.stderr)
    return 0


def take_in_delivery(args: argparse.Namespace) -> int:
    """`intake scan` proposes a unit table; `intake build` turns the confirmed one into samples.tsv."""
    project = args.project.resolve()
    if args.action == "scan":
        directories = [path.resolve() for path in args.directories]
        batch = args.batch or directories[0].name
        written = intake_scan.write_proposal(
            intake_scan.scan(directories), directories, project / "intake" / batch
        )
        print("\n".join(map(str, written)))
        print("Resolve report.md with the user, edit units.tsv, then `intake build`.")
        return 0
    samples = (args.samples or project / "samples.tsv").resolve()
    print("\n".join(intake_scan.build(args.units.resolve(), project, samples, args.replace)))
    return 0


def check_machine(args: argparse.Namespace) -> int:
    findings = doctor.run_checks(REPO, args.project.resolve() if args.project else None)
    print("\n".join(doctor.render(findings)))
    return 1 if any(item.state == doctor.MISSING for item in findings) else 0


def manage_environment_pins(args: argparse.Namespace) -> int:
    if args.action == "lock" and not args.conda_prefix:
        raise UsageError("envs lock needs --conda-prefix")
    items = (
        envlock.lock(REPO, args.conda_prefix.resolve(), args.platform, args.only)
        if args.action == "lock"
        else envlock.status(REPO, args.platform)
    )
    print("\n".join(envlock.report(items)))
    return 0


def freeze_release(args: argparse.Namespace) -> int:
    if args.module_dir:
        from control.module_release import release_with_modules

        print(release_with_modules(REPO, args.output, args.module_dir))
    else:
        print(create_release(REPO, args.output))
    return 0


def diagnose(args: argparse.Namespace) -> int:
    from control.diagnostics import create_case

    case = create_case(args.project, args.run, args.case, REPO)
    print(case)
    print(f"Read {case / 'summary.md'} first; review the bundle before sharing it.")
    return 0


def has_run_record(ctx: Context) -> bool:
    return (ctx.run / "provenance/run.json").is_file()


def print_suggestions(suggestions: list[dict]) -> None:
    for item in suggestions:
        print(render_suggestion(item), file=sys.stderr)


def check_configuration(ctx: Context, inspection: dict, source: Path) -> int:
    """`check`: everything that would stop a run, as JSON on stdout and as advice on stderr."""
    inspection["database_guidance"] = database_guidance(source, inspection)
    problems = intake_errors(ctx)
    try:
        # The same external-source rules run and prepare apply, reported now rather than later.
        source_assets(ctx)
    except IdentityError as exc:
        problems.append(exc)
    inspection["intake_problems"] = [{"code": item.code, "message": str(item)} for item in problems]
    ok = not (inspection["missing_paths"] or problems)
    locked = project_lock.find_lock(source) is not None
    inspection["suggestions"] = project_suggestions("check", source, ok, locked)
    print(json.dumps(inspection, indent=2))
    print_database_guidance(inspection["database_guidance"])
    report_problems(problems, source)
    print_suggestions(inspection["suggestions"])
    return 0 if ok else 2


def report_missing_paths(args: argparse.Namespace, inspection: dict, source: Path) -> None:
    """Stop when configured paths do not exist; `plan` only warns, since it runs nothing."""
    listing = "\n  ".join(inspection["missing_paths"])
    message = (
        f"{len(inspection['missing_paths'])} configured input or resource paths do not exist:\n  {listing}"
    )
    error = ConfigError(message, code="RES005")
    print_database_guidance(database_guidance(source, inspection))
    if args.command != "plan":
        raise error
    print("WARNING: the plan below cannot run yet.", file=sys.stderr)
    print("\n".join(render_error(error, config=source)), file=sys.stderr)


def plan(args: argparse.Namespace, inspection: dict, source: Path) -> int:
    """`plan`: Snakemake's dry run in a throw-away directory."""
    with tempfile.TemporaryDirectory(prefix="virome-plan-") as tmp:
        command = snakemake(REPO, source, tmp, args) + ["--dry-run", "--printshellcmds"]
        if args.profile:
            command += ["--profile", str(args.profile.resolve())]
        status = (
            plan_with_conda_prefix(command, args.conda_prefix)
            if args.conda_prefix is not None
            else subprocess.call(command)
        )
    locked = project_lock.find_lock(source) is not None
    ok = status == 0 and not inspection["missing_paths"]
    print_suggestions(project_suggestions("plan", source, ok, locked))
    return status


def refuse_unready(args: argparse.Namespace, ctx: Context, source: Path) -> None:
    """Every reason not to start that can be known before anything is frozen or written."""
    if args.command in ("run", "resume") and has_run_record(ctx):
        refuse_changed_resume(ctx.run, ctx)
    if args.command == "add":
        check_state(ctx.run)
    if args.command in ("run", "resume", "add"):
        problems = disk_errors(ctx) or intake_errors(ctx)
        if problems:
            report_problems(problems[1:], source)
            raise problems[0]
    if ctx.needs_native_runtime() and (
        platform.system() != "Linux" or platform.machine().lower() not in {"x86_64", "amd64"}
    ):
        raise ConfigError("Scientific execution and environment creation require Linux x86_64", code="RUN004")


def execution_release(ctx: Context, first_lock: bool) -> Path:
    """The frozen code this command runs: this release itself, or a new one of the checkout."""
    if (REPO / "release.json").is_file():
        verify_release(REPO)
        return REPO
    repo = create_release(REPO, ctx.project / ".workflow/releases")
    if first_lock:
        data = project_lock.new_lock(repo.name, project_lock.head_commit(REPO))
        path = project_lock.write_lock(ctx.project, data)
        print(project_lock.describe(path, data) + " (first run of this project)", file=sys.stderr)
    return repo


def adopt_release(ctx: Context, repo: Path) -> None:
    """`resume --adopt-release`: ask the next attempt to continue the run with this code."""
    from control.adopt import request_adoption

    enabled = [name for name in ctx.config["modules"] if ctx.enabled(name)]
    adoption = request_adoption(ctx.run, repo, enabled, repo)
    moved = len(adoption.get("moved_files") or [])
    print(
        f"Adopting release {Path(adoption['to_release']).name[:12]} into {ctx.run} (changed: "
        + (", ".join(adoption["affected_modules"]) or "none")
        + (f"; {moved} files moved with the same content" if moved else "")
        + "); the attempt records it",
        file=sys.stderr,
    )


def refuse_orphaned_jobs(args: argparse.Namespace, ctx: Context) -> None:
    """Stop while Slurm jobs of an interrupted attempt may still write into the run."""
    active, unverified = orphaned_jobs(ctx.run)
    if active:
        raise IdentityError(
            "Slurm jobs submitted by the interrupted attempt are still active: " + ", ".join(active),
            code="IDN012",
        )
    if unverified and not args.skip_orphan_check:
        raise IdentityError(
            "Slurm could not be asked (sacct missing or failed) about jobs of the interrupted "
            f"attempt: {', '.join(unverified)}; confirm with `squeue -j {','.join(unverified)}` "
            "that none is running, then rerun with --skip-orphan-check",
            code="IDN012",
        )


def settle_earlier_attempts(args: argparse.Namespace, ctx: Context, repo: Path) -> None:
    """Record what this attempt changes about the run and clear what an interrupted one left."""
    if args.command == "add":
        added = request_append(ctx, repo)
        print("Appending to " + str(ctx.run) + ": " + ", ".join(added), file=sys.stderr)
    if args.command == "resume":
        if args.adopt_release:
            adopt_release(ctx, repo)
        event = recover_stale_guard(ctx.run)
        if event is not None:
            print(f"Recorded the interrupted attempt and cleared its stale guard: {event}", file=sys.stderr)
    if args.command in ("run", "resume") and has_run_record(ctx):
        refuse_orphaned_jobs(args, ctx)


def conda_prefix_of(args: argparse.Namespace, ctx: Context) -> Path:
    return args.conda_prefix.resolve() if args.conda_prefix else ctx.project / ".workflow/environments"


def prepare_environments(
    args: argparse.Namespace, ctx: Context, repo: Path, source: Path, inspection: dict
) -> int:
    """`prepare --execute`: create the selected environments, then smoke-test each once."""
    conda_prefix = conda_prefix_of(args, ctx)
    # Keep Conda's transient workflow metadata outside the future run identity.
    with tempfile.TemporaryDirectory(prefix="virome-envs-") as tmp:
        command = snakemake(repo, source, tmp, args) + [
            "--software-deployment-method",
            "conda",
            "--conda-create-envs-only",
            "--conda-prefix",
            str(conda_prefix),
        ]
        status = subprocess.call(command)
    if status:
        return status
    environments = [
        Path(item["path"]) for item in inspection["requirements"] if item["kind"] == "environment"
    ]
    print_smoke(smoke_environments(repo, ctx.project, conda_prefix, environments))
    return 0


def unlock_run(args: argparse.Namespace, ctx: Context, repo: Path, source: Path) -> int:
    """Remove Snakemake's lock; reached only once no guard and no submitted job is alive."""
    if (ctx.run / ".writer").exists():
        raise IdentityError("A writer guard is present; run status first", code="IDN005")
    return subprocess.call(snakemake(repo, source, ctx.run, args, native=False) + ["--unlock"])


def start_controller(args: argparse.Namespace, ctx: Context, repo: Path, source: Path) -> int:
    """`run`, `resume` and `add`: hand the frozen configuration to Snakemake."""
    command = snakemake(repo, source, ctx.run, args) + [
        "--software-deployment-method",
        "conda",
        "--rerun-incomplete",
        "--printshellcmds",
        "--conda-prefix",
        str(conda_prefix_of(args, ctx)),
    ]
    if args.profile:
        command += ["--profile", str(args.profile.resolve())]
    if keep_going_requested(args.keep_going, args.profile):
        print(KEEP_GOING_WARNING, file=sys.stderr)
    if args.keep_going:
        command += ["--keep-going"]
    if args.command in ("run", "resume"):
        from control.adopt import adopted_rerun_arguments

        command += adopted_rerun_arguments(ctx.run, args.native)
    # The attempt records these, so `status` can print a resume or add that runs the same way.
    env = execution_environment(execution_record(args.profile, args.cores, args.conda_prefix))
    if args.detach:
        started = start_detached(command, ctx.run, args.config.resolve(), env=env)
        print("\n".join(follow_instructions(started)))
        return 0
    return subprocess.call(command, env=env)


def execute(args: argparse.Namespace, ctx: Context, inspection: dict, source: Path, first_lock: bool) -> int:
    """`prepare --execute`, `run`, `resume` and `add`: refuse, freeze, settle, then start."""
    refuse_unready(args, ctx, source)
    repo = execution_release(ctx, first_lock)
    settle_earlier_attempts(args, ctx, repo)
    frozen = freeze_configuration(ctx)
    if args.profile:
        verify_profile(args.profile, repo)
    if args.command == "prepare":
        return prepare_environments(args, ctx, repo, frozen, inspection)
    if getattr(args, "unlock", False):
        failed = unlock_run(args, ctx, repo, frozen)
        if failed:
            return failed
    return start_controller(args, ctx, repo, frozen)


def configured_command(args: argparse.Namespace) -> int:
    """The commands that start from one editable configuration (CONFIGURED_COMMANDS)."""
    source = args.config.resolve()
    if args.cores is not None and args.cores < 1:
        raise ConfigError("--cores must be positive", code="RUN002")
    if getattr(args, "rehearse", False):
        return rehearse(args, source)
    ctx, inspection = inspect_configuration(source, args)
    args.enabled = inspection.get("modules")
    args.inspected_run = getattr(ctx, "run", None)
    first_lock = unlocked_project(args.command, ctx, source)
    if args.command == "snapshot":
        print(freeze_configuration(ctx))
        return 0
    if args.command == "check":
        return check_configuration(ctx, inspection, source)
    if args.command == "prepare" and not args.execute:
        print(json.dumps(inspection, indent=2))
        print(
            "Use --execute to create environments. Prepare databases separately using the documented database workflow."
        )
        return 0
    if args.command == "resume" and not has_run_record(ctx):
        raise ConfigError("No owned run to resume; use run for a new run directory", code="RUN003")
    if inspection["missing_paths"] and args.command != "prepare":
        report_missing_paths(args, inspection, source)
    if args.command == "plan":
        return plan(args, inspection, source)
    return execute(args, ctx, inspection, source, first_lock)


# What each command does; control/command_line.py says which words it takes.
HANDLERS: dict[str, Callable[[argparse.Namespace], int]] = {
    "init": initialize,
    "adopt": adopt_folder,
    "release": freeze_release,
    "extend": extend,
    "diagnose": diagnose,
    "status": show_status,
    "lock": write_lock,
    "upgrade": upgrade,
    "intake": take_in_delivery,
    "methods": write_run_report,
    "audit": write_run_report,
    "export": write_run_report,
    "crate": write_run_report,
    "claims": check_claims,
    "sensitivity": vary_setting,
    "compare": compare_runs,
    "doctor": check_machine,
    "envs": manage_environment_pins,
    "skills": manage_skills,
    **dict.fromkeys(CONFIGURED_COMMANDS, configured_command),
}


def accepted_native_flags(args: argparse.Namespace, native: list[str]) -> list[str]:
    """The Snakemake words after ``--``, or an error for one this command must not pass on."""
    accepted = check_native(native, args.command)
    names_target = any(word.split("=")[0] in ("--until", "-U") for word in accepted)
    if getattr(args, "stage", None) and names_target:
        raise ConfigError("Use either --stage or a native --until, not both", code="RUN008")
    return accepted


def report_failure(exc: Exception, args: argparse.Namespace) -> None:
    """The error with its code and NEXT line, and database advice when that is what is missing."""
    config = getattr(args, "config", None)
    run = getattr(args, "run", None) or args.inspected_run
    print("\n".join(render_error(exc, config=config and config.resolve(), run=run)), file=sys.stderr)
    if config is not None and REQUIRED_MARKER in str(exc):
        print_database_guidance(database_guidance(config.resolve(), error_text=str(exc)))


def main(argv: list[str] | None = None) -> int:
    parser = build_parser(__doc__, STAGES)
    words = argv if argv is not None else sys.argv[1:]
    removed = REMOVED_COMMANDS.get(words[0]) if words else None
    if removed:
        print(removed, file=sys.stderr)
        return 2
    words, native = split_native(list(words))
    args = parser.parse_args(words)
    args.argv = list(words)
    args.native = []
    args.inspected_run = None  # the run of the configuration, once a command has read it
    if native and args.command not in ("plan", "run", "resume", "add"):
        parser.error("native Snakemake flags after -- work only with plan, run, resume and add")
    try:
        args.native = accepted_native_flags(args, native)
        return HANDLERS[args.command](args)
    except UsageError as exc:
        parser.error(str(exc))
    except (ConfigError, IdentityError, OSError, ValueError) as exc:
        report_failure(exc, args)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
