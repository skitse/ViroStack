"""Read-only readiness check of a machine for ViroStack, reported all at once.

``pipeline.py doctor --project PROJECT`` reads the project's site card (``site.yaml``) when there
is one and checks the platform, Python, Snakemake, Conda, the scheduler commands, the run mode
chosen with the user against the site's rules (a job may not call sbatch, no long login processes), the site paths,
the databases already prepared under the database root, free disk space and the assistant skills.
Every problem line ends with what to do next. Nothing is installed or changed.
"""

from __future__ import annotations

import platform
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from lib.legacy_routing import route_for_method

import yaml

from control.config import ConfigError, check_controller_version

OK, WARN, MISSING = "ok", "warn", "missing"
MIN_CONDA = (24, 7, 1)
MIN_FREE_GB = 100


@dataclass(frozen=True)
class Finding:
    state: str
    item: str
    detail: str
    next_step: str = ""


def version_tuple(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.split(".")[:3] if part.isdigit())


def load_site(project: Path | None) -> tuple[dict, list[Finding]]:
    if project is None:
        return {}, []
    path = project / "site.yaml"
    if not path.is_file():
        return {}, [
            Finding(
                WARN,
                "site card",
                f"{path} not found",
                "run `pipeline.py init` or copy the template from skills/virome-use/references/getting-started.md",
            )
        ]
    data = yaml.safe_load(path.read_text()) or {}
    unfilled = sorted(key for key, value in flatten(data).items() if value == "REPLACE")
    if unfilled:
        return data, [Finding(MISSING, "site card", "not filled: " + ", ".join(unfilled), f"edit {path}")]
    return data, [Finding(OK, "site card", str(path))]


def flatten(data: dict, prefix: str = "") -> dict:
    flat = {}
    for key, value in data.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(flatten(value, name + "."))
        else:
            flat[name] = value
    return flat


def check_platform() -> Finding:
    system, machine = platform.system(), platform.machine().lower()
    if system == "Linux" and machine in {"x86_64", "amd64"}:
        return Finding(OK, "platform", f"{system} {machine}")
    return Finding(
        WARN,
        "platform",
        f"{system} {machine}: only init, check, plan and status work here",
        "run analyses on a Linux x86_64 machine",
    )


def check_python() -> Finding:
    current = sys.version_info[:3]
    text = ".".join(map(str, current))
    if current >= (3, 11):
        return Finding(OK, "python", f"{text} at {sys.executable}")
    return Finding(
        MISSING,
        "python",
        f"{text} is too old",
        "use the controller environment's python (workflow/envs/README.md)",
    )


def check_snakemake() -> Finding:
    try:
        from importlib.metadata import PackageNotFoundError, version

        installed = version("snakemake")
    except PackageNotFoundError:
        return Finding(
            MISSING,
            "snakemake",
            "not installed for this python",
            "create the controller environment (workflow/envs/README.md)",
        )
    try:
        check_controller_version(installed)
    except ConfigError as error:
        return Finding(
            MISSING, "snakemake", str(error), "create the controller environment (workflow/envs/README.md)"
        )
    return Finding(OK, "snakemake", installed)


def check_conda(runner: Callable[..., subprocess.CompletedProcess] = subprocess.run) -> Finding:
    executable = shutil.which("conda")
    if not executable:
        return Finding(
            MISSING,
            "conda",
            "not on PATH",
            "install Miniforge or load the site's conda module (skills/virome-use/references/environments.md)",
        )
    try:
        output = runner([executable, "--version"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return Finding(
            WARN, "conda", f"{executable} did not answer --version", "check the conda installation"
        )
    found = output.split()[-1] if output.split() else "?"
    if version_tuple(found) >= MIN_CONDA:
        return Finding(OK, "conda", f"{found} at {executable}")
    return Finding(
        MISSING,
        "conda",
        f"{found} is older than {'.'.join(map(str, MIN_CONDA))}",
        "install a newer conda in your own prefix (skills/virome-use/references/environments.md)",
    )


def check_scheduler(site: dict) -> list[Finding]:
    if site.get("scheduler", "slurm") != "slurm":
        return [Finding(OK, "scheduler", "local execution")]
    missing = [name for name in ("sbatch", "squeue", "sacct") if not shutil.which(name)]
    if not missing:
        return [Finding(OK, "scheduler", "sbatch, squeue and sacct found")]
    state = WARN if site else MISSING
    return [
        Finding(
            state,
            "scheduler",
            "not on PATH: " + ", ".join(missing),
            "run doctor on the cluster login node, or set scheduler: local in site.yaml",
        )
    ]


RUN_MODES = ("login-controller", "controller-job", "one-allocation", "mixed")
RUN_MODE_GUIDE = "skills/virome-use/references/run-modes.md"


def check_run_mode(site: dict) -> list[Finding]:
    """The run mode chosen with the user (site card ``slurm.run_mode``) against the site's own rules."""
    if not site or site.get("scheduler", "slurm") != "slurm":
        return []
    slurm = site.get("slurm") or {}
    mode = slurm.get("run_mode")
    if mode == "REPLACE":
        return []  # load_site already names the unfilled field
    if mode is None:
        return [
            Finding(
                WARN,
                "run mode",
                "slurm.run_mode not chosen",
                f"ask the user how this project should run ({RUN_MODE_GUIDE}) and record it in site.yaml",
            )
        ]
    if mode not in RUN_MODES:
        return [
            Finding(
                MISSING, "run mode", f"unknown slurm.run_mode {mode!r}", "use one of " + ", ".join(RUN_MODES)
            )
        ]
    if mode == "controller-job" and slurm.get("jobs_may_submit_jobs") is False:
        return [
            Finding(
                MISSING,
                "run mode",
                "controller-job needs a job that calls sbatch, and this site does not allow it",
                f"choose login-controller, one-allocation or mixed with the user ({RUN_MODE_GUIDE})",
            )
        ]
    if mode == "login-controller" and slurm.get("login_node_long_processes") is False:
        return [
            Finding(
                MISSING,
                "run mode",
                "login-controller needs a process that runs for days on a login node, and this site does not allow it",
                f"choose one-allocation, controller-job or mixed with the user ({RUN_MODE_GUIDE})",
            )
        ]
    detail = "per stage, as PLAN.md records" if mode == "mixed" else mode
    return [Finding(OK, "run mode", detail)]


def check_paths(site: dict) -> list[Finding]:
    findings = []
    paths = site.get("paths") or {}
    for key in ("workflow", "controller_python", "conda_prefix", "databases"):
        value = paths.get(key)
        if not value or value == "REPLACE":
            continue
        path = Path(str(value)).expanduser()
        if path.exists():
            findings.append(Finding(OK, f"paths.{key}", str(path)))
        else:
            findings.append(
                Finding(
                    MISSING,
                    f"paths.{key}",
                    f"{path} does not exist",
                    f"create it or correct site.yaml paths.{key}",
                )
            )
    return findings


def prepared_databases(root: Path) -> list[str]:
    """NAME/VERSION entries under a database root that carry a manifest (prepared by manage.py)."""
    return sorted(
        f"{manifest.parent.parent.name}/{manifest.parent.name}" for manifest in root.glob("*/*/manifest.json")
    )


def check_databases(site: dict) -> list[Finding]:
    root = (site.get("paths") or {}).get("databases")
    if not root or root == "REPLACE" or not Path(str(root)).expanduser().is_dir():
        return []
    found = prepared_databases(Path(str(root)).expanduser())
    if not found:
        return [
            Finding(
                WARN,
                "databases",
                f"no NAME/VERSION/manifest.json under {root}",
                "prepare or register databases (docs/usage/databases.md)",
            )
        ]
    return [Finding(OK, "databases", f"{len(found)} prepared: " + ", ".join(found))]


def check_disk(project: Path | None, site: dict) -> list[Finding]:
    findings = []
    places = [project] if project else []
    scratch = (site.get("paths") or {}).get("scratch")
    if scratch:
        places.append(Path(str(scratch)).expanduser())
    for place in places:
        existing = next((p for p in [place, *place.parents] if p.exists()), None)
        if existing is None:
            continue
        free = shutil.disk_usage(existing).free / 1e9
        state = OK if free >= MIN_FREE_GB else WARN
        findings.append(
            Finding(
                state,
                "disk",
                f"{free:.0f} GB free at {existing}",
                "" if state == OK else route_for_method("contigs")["storage_note"],
            )
        )
    return findings


def check_skills(repo: Path) -> Finding:
    from control.skills_install import DEFAULT_TARGETS, inspect

    states = {item.state for item in inspect(repo, DEFAULT_TARGETS)}
    if states <= {"current"}:
        return Finding(OK, "assistant skills", "installed")
    return Finding(
        WARN, "assistant skills", "not installed or outdated", "python scripts/pipeline.py skills install"
    )


def run_checks(repo: Path, project: Path | None) -> list[Finding]:
    site, findings = load_site(project)
    findings += [check_platform(), check_python(), check_snakemake(), check_conda()]
    findings += check_scheduler(site) + check_run_mode(site) + check_paths(site)
    findings += check_databases(site) + check_disk(project, site)
    findings.append(check_skills(repo))
    return findings


def render(findings: list[Finding]) -> list[str]:
    lines = []
    for finding in findings:
        lines.append(f"{finding.state:7} {finding.item:18} {finding.detail}")
        if finding.next_step and finding.state != OK:
            lines.append(f"{'':26}NEXT: {finding.next_step}")
    missing = sum(finding.state == MISSING for finding in findings)
    warned = sum(finding.state == WARN for finding in findings)
    lines.append(f"{missing} missing, {warned} warnings.")
    return lines
