"""Lock rule environments: write Snakemake pin files from environments known to work.

An environment YAML in ``workflow/envs/`` (or a module directory's ``envs/``) states what a rule
needs (tool and version). A pin file next to it, ``NAME.linux-64.pin.txt``, is the exact result:
every package's download URL and MD5, as Conda installed it. When a pin file exists, Snakemake creates the environment from it with
``conda create --file`` (no dependency solving, identical packages everywhere) and falls back to
the YAML only if that fails. YAML plus pin file is the declarative record of an environment.

``lock`` reads the ``conda-meta`` records of environments Snakemake already built under a
``--conda-prefix`` (for example the ones every verification ran with) and writes the pin files.
The content is deterministic, so locking unchanged environments again changes nothing.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

from control.config import ConfigError
from control.modules import RESERVED_ENVS, environment_index
from control.smoke import find_prefix

if TYPE_CHECKING:
    from packaging.version import Version


NOT_RULE_ENVIRONMENTS = set(RESERVED_ENVS)


@dataclass(frozen=True)
class Locked:
    name: str
    state: str  # written, unchanged, not_built, pinned, unpinned
    path: Path
    packages: int = 0


def rule_environments(repo: Path) -> list[Path]:
    try:
        index = environment_index(repo)
    except ValueError as exc:
        raise ConfigError(str(exc), code="ENV004") from exc
    return sorted(path for name, path in index.items() if name not in NOT_RULE_ENVIRONMENTS)


def pin_path(environment: Path, platform: str) -> Path:
    return environment.with_name(f"{environment.stem}.{platform}.pin.txt")


def pin_text(prefix: Path, platform: str) -> tuple[str, int]:
    """Explicit Conda spec of a built environment; refuses records it cannot pin exactly."""
    lines, problems = [], []
    for meta in sorted((prefix / "conda-meta").glob("*.json")):
        record = json.loads(meta.read_text())
        url, md5, subdir = record.get("url"), record.get("md5"), record.get("subdir")
        if not url or not md5:
            problems.append(f"{meta.name}: no download URL or MD5 recorded")
        elif subdir not in (platform, "noarch"):
            problems.append(f"{meta.name}: built for {subdir}, not {platform}")
        else:
            lines.append(f"{url}#{md5}")
    if problems:
        raise ConfigError(
            f"Environment {prefix} cannot be pinned exactly: " + "; ".join(problems[:5]), code="ENV003"
        )
    if not lines:
        raise ConfigError(f"Environment {prefix} has no Conda package records", code="ENV003")
    header = (
        f"# Exact packages for {platform} from a verified install. "
        "Regenerate with `pipeline.py envs lock`; edit the YAML, not this file.\n"
    )
    return header + "@EXPLICIT\n" + "\n".join(lines) + "\n", len(lines)


def lock(
    repo: Path, conda_prefix: Path, platform: str = "linux-64", only: list[str] | None = None
) -> list[Locked]:
    results = []
    for environment in rule_environments(repo):
        if only and environment.stem not in only:
            continue
        target = pin_path(environment, platform)
        prefix = find_prefix(conda_prefix, environment)
        if prefix is None:
            results.append(Locked(environment.stem, "not_built", target))
            continue
        text, count = pin_text(prefix, platform)
        if target.is_file() and target.read_text() == text:
            results.append(Locked(environment.stem, "unchanged", target, count))
            continue
        target.write_text(text)
        results.append(Locked(environment.stem, "written", target, count))
    return results


def status(repo: Path, platform: str = "linux-64") -> list[Locked]:
    results = []
    for environment in rule_environments(repo):
        target = pin_path(environment, platform)
        if target.is_file():
            count = len(pinned_versions(target.read_text()))
            state = "stale" if pin_problems(environment, target) else "pinned"
            results.append(Locked(environment.stem, state, target, count))
        else:
            results.append(Locked(environment.stem, "unpinned", target))
    return results


def pinned_versions(text: str) -> dict[str, str]:
    """Package name -> version from the URLs of an explicit spec."""
    versions = {}
    for line in text.splitlines():
        if not line.strip() or line.startswith(("#", "@")):
            continue
        filename = re.sub(r"\.(conda|tar\.bz2)$", "", line.split("#")[0].rsplit("/", 1)[1])
        name, version, _build = filename.rsplit("-", 2)
        versions[name] = version
    return versions


def _version(text: str) -> Version | None:
    from packaging.version import InvalidVersion, Version

    try:
        return Version(text)
    except InvalidVersion:
        return None


def requirement_problem(requirement: str, versions: dict[str, str]) -> str | None:
    """Why a YAML requirement (``tool``, ``tool=1.2``, ``tool==1.2.3``, ``tool<81``) is not met, or None."""
    match = re.match(r"^([A-Za-z0-9_.\-]+)\s*(.*)$", requirement.split("::")[-1].strip())
    name, rest = match.group(1), match.group(2).strip()
    if name not in versions:
        return f"{name} is not in the pin file"
    have = versions[name]
    for part in filter(None, (piece.strip() for piece in rest.split(","))):
        operator = re.match(r"^(==|>=|<=|!=|=|<|>)(.+)$", part)
        if not operator:
            return f"cannot read requirement {requirement}"
        op, want = operator.group(1), operator.group(2).strip()
        if op == "=":
            ok = have == want or have.startswith(want.rstrip("*").rstrip(".") + ".")
        elif op == "==":
            ok = have == want
        else:
            a, b = _version(have), _version(want)
            if a is None or b is None:
                return f"cannot compare {name} {have} {op} {want}"
            ok = {">=": a >= b, "<=": a <= b, ">": a > b, "<": a < b, "!=": a != b}[op]
        if not ok:
            return f"{name} {have} does not satisfy {part}"
    return None


def pin_problems(environment: Path, pin: Path) -> list[str]:
    """Requirements of the YAML that the pin file does not meet (a stale pin after a YAML edit)."""
    spec = yaml.safe_load(environment.read_text()) or {}
    versions = pinned_versions(pin.read_text())
    problems = []
    for item in spec.get("dependencies", []):
        if isinstance(item, dict):
            problems.append("the YAML has a pip section, which a pin file cannot hold")
        elif (problem := requirement_problem(str(item), versions)) is not None:
            problems.append(problem)
    return problems


def report(items: list[Locked]) -> list[str]:
    lines = [f"{item.state:9} {item.name:16} {item.packages:4} packages  {item.path.name}" for item in items]
    if any(item.state == "not_built" for item in items):
        lines.append(
            "not_built: no environment for this YAML under the prefix; build it first with "
            "`pipeline.py prepare --config CONFIG --execute --conda-prefix PREFIX`."
        )
    if any(item.state == "stale" for item in items):
        lines.append(
            "stale: the YAML asks for something the pin file does not contain; build the environment "
            "from the YAML and run `envs lock` again, or remove the pin file."
        )
    if any(item.state == "written" for item in items):
        lines.append(
            "Pin files are part of the code release: commit them, and note in CHANGELOG.md that the "
            "environments are now locked. New runs build from them; existing runs keep their environments."
        )
    return lines
